import {endpoint} from '../utils/response.js';
import {run,get} from '../controllers/reconstructionController.js';
export default endpoint({GET:get,POST:run});
